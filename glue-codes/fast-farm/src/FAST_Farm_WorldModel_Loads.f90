! SPDX-License-Identifier: Apache-2.0
! Aerodynamic loads and static torsion of three blades for a given motion of the rotor (SI, radians).
!
! air_loads maps the motion and an assumed section angle to the modal forces, the shaft torques and
! the section angle that these loads produce. The time integration iterates on that angle together
! with the accelerations. air_jvp and air_vjp are the derivative of the map and its transpose.
module FAST_Farm_WorldModel_Loads
   use FAST_Farm_WorldModel, only: wp
   use FAST_Farm_WorldModel_Wind
   use FAST_Farm_WorldModel_Aero
   use FAST_Farm_WorldModel_Blade
   implicit none
   private
   integer, parameter, public :: nmode = 5, nblade = 3, nstation = 49
   public :: accumulate_wind
   public :: AirModel, RotorMotion, AirLoads, AirLinearization, air_loads, air_jvp, air_vjp
   real(wp), parameter :: pi = acos(-1._wp), axis(3) = [1._wp,0._wp,0._wp]

   type AirModel
      type(AeroModel) :: aero
      type(BladeModel) :: blade
      type(WindSection) :: wind
      type(WindSection), allocatable :: direction
      logical :: wind_adjoint = .false.
      real(wp) :: tilt = 0
      ! Modal matrix of phi_i . (z cross phi_j).
      real(wp) :: spin(nmode,nmode) = 0
      ! Station of the bending moments in AirLoads.
      integer :: station = 1
   end type

   ! Everything the equations of motion are evaluated at: a midpoint or a sample, or a direction or
   ! cotangent of these. p and a are q' and q'' in root axes, which turn with the pitch.
   type RotorMotion
      real(wp) :: psi = 0, omega = 0, accel = 0, h = 0
      real(wp), dimension(nmode,nblade) :: q = 0, p = 0, a = 0
      real(wp) :: pitch(nblade) = 0, pitch_rate(nblade) = 0
      real(wp) :: yaw=0, rate_y=0, acc_y=0, cmd_rate=0
   end type

   ! The two rows of moment are the bending moment as BeamDyn reports it and the physical one, the
   ! integral of the loads outboard of the station.
   type AirLoads
      real(wp) :: vertical(nblade) = 0
      real(wp) :: modal(nmode,nblade) = 0, torque(nblade) = 0, angle(nstation,nblade) = 0, moment(2,nblade) = 0
   end type

   type AirLinearization
      private
      type(RotorMotion) :: at
      type(WindWeights), allocatable :: weights(:,:)
      real(wp) :: direct(3,naero,nblade) = 0
      type(MotionLinearization) :: motion(nblade)
      type(NodeLinearization) :: nodes(nblade)
      type(LoadLinearization) :: loads(nblade)
      type(AeroLinearization) :: aero
      real(wp) :: wind(3,3,naero,nblade), frame(3,3), turned(3,naero,nblade), yaw_flow(3,naero,nblade)
   end type
contains
   ! Columns are the shaft axis and two axes that turn with blade 1, in ground axes. The blades keep
   ! their directions in this frame, so the disk mean depends on the azimuth through the flow only.
   pure function rotor_frame(tilt, psi) result(f)
      real(wp), intent(in) :: tilt, psi
      real(wp) :: f(3,3)
      f(:,1) = [cos(tilt), 0._wp, sin(tilt)]
      f(:,3) = [-sin(tilt)*cos(psi), -sin(psi), cos(tilt)*cos(psi)]
      f(:,2) = cross(f(:,3), f(:,1))
   end function

   pure function cross(a, b) result(c)
      real(wp), intent(in) :: a(3), b(3)
      real(wp) :: c(3)
      c = [a(2)*b(3)-a(3)*b(2), a(3)*b(1)-a(1)*b(3), a(1)*b(2)-a(2)*b(1)]
   end function

   pure function phase(b) result(angle)
      integer, intent(in) :: b
      real(wp) :: angle
      angle = 2*pi*(b-1)/nblade
   end function

   pure function blade_directions() result(d)
      real(wp) :: d(3,nblade)
      integer :: b
      do b=1,nblade
         d(:,b) = [0._wp, -sin(phase(b)), cos(phase(b))]
      end do
   end function

   ! Motion of one blade with the state velocity v = q' - rate*spin*q and its time derivative.
   type(MotionInput) function blade_motion(m, s, b) result(x)
      type(AirModel), intent(in) :: m
      type(RotorMotion), intent(in) :: s
      integer, intent(in) :: b
      x%azimuth = s%psi+phase(b)
      x%rate_y = s%rate_y
      x%acc_y = s%acc_y
      x%q = s%q(:,b)
      x%v = s%p(:,b)-s%pitch_rate(b)*matmul(m%spin,s%q(:,b))
      x%dv = s%a(:,b)-s%pitch_rate(b)*matmul(m%spin,s%p(:,b))
      x%omega = s%omega
      x%accel = s%accel
      x%pitch = s%pitch(b)
      x%pitch_rate = s%pitch_rate(b)
   end function

   ! `allowed` marks the nodes that may take the upper inflow branch, `used` those that take it.
   ! `before` selects the wind just before a jump of the inflow clock at `time`.
   subroutine air_loads(m, time, before, s, angle, y, used, message, allowed, lin)
      type(AirModel), intent(in) :: m
      real(wp), intent(in) :: time, angle(nstation,nblade)
      logical, intent(in) :: before
      type(RotorMotion), intent(in) :: s
      type(AirLoads), intent(out) :: y
      logical, intent(out) :: used(naero,nblade)
      character(*), intent(out) :: message
      logical, optional, intent(in) :: allowed(naero,nblade)
      type(AirLinearization), optional, intent(out) :: lin
      type(MotionOutput) :: move(nblade)
      type(NodeInput) :: x
      type(NodeOutput) :: node
      type(LoadInput) :: li
      type(LoadOutput) :: lo
      real(wp), dimension(naero,nblade) :: vx, vy, theta
      real(wp) :: flow(3,naero,nblade), density(3,naero,nblade), frame(3,3), place(3,naero)
      integer :: b, i
      if (present(lin).and.m%wind_adjoint) allocate(lin%weights(naero,nblade))
      frame = matmul(rotate(s%yaw),rotor_frame(m%tilt, s%psi))
      do b=1,nblade
         if (present(lin)) then
            call motion_of(lin%motion(b))
         else
            call motion_of()
         end if
         if (message/='') return
         x%position = move(b)%position
         x%velocity = move(b)%velocity
         x%bent = move(b)%bent
         x%angle = angle(:,b)
         x%yaw = s%yaw
         x%rate_y = s%rate_y
         x%pitch = s%pitch(b)
         x%azimuth = s%psi+phase(b)
         x%omega = s%omega
         x%pitch_rate = s%pitch_rate(b)
         call node_positions(m%blade, x, place, message)
         if (message/='') return
         do i=1,naero
            if (present(lin)) then
               if (m%wind_adjoint) then
                  call sample(m%wind,time,place(:,i),x%wind(:,i),message,lin%wind(:,:,i,b),lin%weights(i,b),before)
               else
                  call sample(m%wind,time,place(:,i),x%wind(:,i),message,lin%wind(:,:,i,b),before=before)
               end if
               if (message==''.and.allocated(m%direction)) &
                  call sample(m%direction,time,place(:,i),lin%direct(:,i,b),message,before=before)
            else
               call sample(m%wind, time, place(:,i), x%wind(:,i), message, before=before)
            end if
            if (message/='') then
               write(message,'(a,i0,a,i0)') trim(message)//' at blade ',b,', node ',i
               return
            end if
         end do
         if (present(lin)) then
            call nodes(m%blade, x, node, message, lin%nodes(b))
         else
            call nodes(m%blade, x, node, message)
         end if
         if (message/='') return
         vx(:,b) = node%vx
         vy(:,b) = node%vy
         theta(:,b) = node%theta
         flow(:,:,b) = matmul(transpose(frame),node%relative)
      end do
      if (present(lin)) then
         lin%at = s
         lin%frame = frame
         ! Derivative of the flow in rotor axes with respect to the azimuth, at a fixed ground flow.
         do b=1,nblade
            do i=1,naero
               lin%turned(:,i,b) = -cross(axis, flow(:,i,b))
               lin%yaw_flow(:,i,b) = -cross(frame(3,:),flow(:,i,b))
            end do
         end do
         call aero_loads(m%aero, vx, vy, theta, flow, axis, blade_directions(), density, used, message, allowed, lin%aero)
      else
         call aero_loads(m%aero, vx, vy, theta, flow, axis, blade_directions(), density, used, message, allowed)
      end if
      if (message/='') return
      do b=1,nblade
         li%position = move(b)%position
         li%acceleration = move(b)%acceleration
         li%bent = move(b)%bent
         li%angle = angle(:,b)
         li%rate_y = s%rate_y
         li%acc_y = s%acc_y
         li%pitch = s%pitch(b)
         li%azimuth = s%psi+phase(b)
         li%h = merge(s%h, 0._wp, b==1)
         li%load = density(:,:,b)
         li%q = s%q(:,b)
         li%omega = s%omega
         li%accel = s%accel
         li%pitch_rate = s%pitch_rate(b)
         if (present(lin)) then
            call loads(m%blade, li, m%station, lo, message, lin%loads(b))
         else
            call loads(m%blade, li, m%station, lo, message)
         end if
         if (message/='') return
         y%modal(:,b) = lo%modal
         y%torque(b) = lo%torque
         y%vertical(b) = lo%vertical
         y%angle(:,b) = lo%angle
         y%moment(:,b) = [lo%myl,lo%physical]
      end do
   contains
      subroutine motion_of(tangent)
         type(MotionLinearization), optional, intent(out) :: tangent
         call motion(m%blade, blade_motion(m,s,b), move(b), message, tangent)
      end subroutine
   end subroutine

   subroutine air_jvp(m, lin, ds, dangle, dy, message)
      type(AirModel), intent(in) :: m
      type(AirLinearization), intent(in) :: lin
      type(RotorMotion), intent(in) :: ds
      real(wp), intent(in) :: dangle(nstation,nblade)
      type(AirLoads), intent(out) :: dy
      character(*), intent(out) :: message
      type(MotionInput) :: dx
      type(MotionOutput) :: move(nblade)
      type(NodeInput) :: x
      type(NodeOutput) :: node
      type(LoadInput) :: li
      type(LoadOutput) :: lo
      real(wp), dimension(naero,nblade) :: vx, vy, theta
      real(wp) :: flow(3,naero,nblade), density(3,naero,nblade)
      integer :: b
      do b=1,nblade
         ! The products with the pitch rate in blade_motion need the base motion as well.
         dx = blade_motion(m, ds, b)
         dx%azimuth = ds%psi
         associate (rate => lin%at%pitch_rate(b), drate => ds%pitch_rate(b))
            dx%v = ds%p(:,b)-matmul(m%spin, rate*ds%q(:,b)+drate*lin%at%q(:,b))
            dx%dv = ds%a(:,b)-matmul(m%spin, rate*ds%p(:,b)+drate*lin%at%p(:,b))
         end associate
         call motion_jvp(lin%motion(b), dx, move(b), message)
         if (message/='') return
         x%position = move(b)%position
         x%velocity = move(b)%velocity
         x%bent = move(b)%bent
         x%angle = dangle(:,b)
         x%yaw = ds%yaw
         x%rate_y = ds%rate_y
         x%pitch = ds%pitch(b)
         x%azimuth = ds%psi
         x%omega = ds%omega
         x%pitch_rate = ds%pitch_rate(b)
         x%wind = lin%direct(:,:,b)
         call nodes_jvp(m%blade, lin%nodes(b), x, node, message, lin%wind(:,:,:,b))
         if (message/='') return
         vx(:,b) = node%vx
         vy(:,b) = node%vy
         theta(:,b) = node%theta
         flow(:,:,b) = matmul(transpose(lin%frame),node%relative)+ds%psi*lin%turned(:,:,b)+ds%yaw*lin%yaw_flow(:,:,b)
      end do
      call aero_jvp(lin%aero, vx, vy, theta, flow, density, message)
      if (message/='') return
      do b=1,nblade
         li%position = move(b)%position
         li%acceleration = move(b)%acceleration
         li%bent = move(b)%bent
         li%angle = dangle(:,b)
         li%rate_y = ds%rate_y
         li%acc_y = ds%acc_y
         li%pitch = ds%pitch(b)
         li%azimuth = ds%psi
         li%h = merge(ds%h, 0._wp, b==1)
         li%load = density(:,:,b)
         li%q = ds%q(:,b)
         li%omega = ds%omega
         li%accel = ds%accel
         li%pitch_rate = ds%pitch_rate(b)
         call loads_jvp(m%blade, lin%loads(b), li, lo, message)
         if (message/='') return
         dy%modal(:,b) = lo%modal
         dy%torque(b) = lo%torque
         dy%vertical(b) = lo%vertical
         dy%angle(:,b) = lo%angle
         dy%moment(:,b) = [lo%myl,lo%physical]
      end do
   end subroutine

   subroutine air_vjp(m, lin, ybar, sbar, anglebar, message, windbar)
      real(wp), intent(out) :: windbar(3,naero,nblade)
      type(AirModel), intent(in) :: m
      type(AirLinearization), intent(in) :: lin
      type(AirLoads), intent(in) :: ybar
      type(RotorMotion), intent(out) :: sbar
      real(wp), intent(out) :: anglebar(nstation,nblade)
      character(*), intent(out) :: message
      type(MotionInput) :: x
      type(MotionOutput) :: move(nblade)
      type(NodeInput) :: ni
      type(NodeOutput) :: node
      type(LoadInput) :: li
      type(LoadOutput) :: lo
      real(wp), dimension(naero,nblade) :: vx, vy, theta
      real(wp) :: flow(3,naero,nblade), density(3,naero,nblade)
      integer :: b
      do b=1,nblade
         lo = LoadOutput()
         lo%modal = ybar%modal(:,b)
         lo%torque = ybar%torque(b)
         lo%vertical = ybar%vertical(b)
         lo%angle = ybar%angle(:,b)
         lo%myl = ybar%moment(1,b)
         lo%physical = ybar%moment(2,b)
         call loads_vjp(m%blade, lin%loads(b), lo, li, message)
         if (message/='') return
         move(b)%position = li%position
         move(b)%acceleration = li%acceleration
         move(b)%bent = li%bent
         anglebar(:,b) = li%angle
         sbar%pitch(b) = li%pitch
         sbar%psi = sbar%psi+li%azimuth
         sbar%rate_y = sbar%rate_y+li%rate_y
         sbar%acc_y = sbar%acc_y+li%acc_y
         if (b==1) sbar%h = li%h
         sbar%q(:,b) = li%q
         sbar%omega = sbar%omega+li%omega
         sbar%accel = sbar%accel+li%accel
         sbar%pitch_rate(b) = li%pitch_rate
         density(:,:,b) = li%load
      end do
      call aero_vjp(lin%aero, density, vx, vy, theta, flow, message)
      if (message/='') return
      do b=1,nblade
         sbar%psi = sbar%psi+sum(flow(:,:,b)*lin%turned(:,:,b))
         node%position = 0
         node%velocity = 0
         node%relative = matmul(lin%frame,flow(:,:,b))
         node%vx = vx(:,b)
         node%vy = vy(:,b)
         node%theta = theta(:,b)
         call nodes_vjp(m%blade, lin%nodes(b), node, ni, message, lin%wind(:,:,:,b))
         if (message/='') return
         windbar(:,:,b) = ni%wind
         move(b)%position = move(b)%position+ni%position
         move(b)%velocity = ni%velocity
         move(b)%bent = move(b)%bent+ni%bent
         anglebar(:,b) = anglebar(:,b)+ni%angle
         sbar%pitch(b) = sbar%pitch(b)+ni%pitch
         sbar%yaw = sbar%yaw+ni%yaw+sum(flow(:,:,b)*lin%yaw_flow(:,:,b))
         sbar%psi = sbar%psi+ni%azimuth
         call motion_vjp(lin%motion(b), move(b), x, message)
         if (message/='') return
         associate (rate => lin%at%pitch_rate(b))
            sbar%a(:,b) = x%dv
            sbar%p(:,b) = x%v-rate*matmul(x%dv,m%spin)
            sbar%q(:,b) = sbar%q(:,b)+x%q-rate*matmul(x%v,m%spin)
            sbar%pitch_rate(b) = sbar%pitch_rate(b)+ni%pitch_rate+x%pitch_rate &
                                 -dot_product(x%v,matmul(m%spin,lin%at%q(:,b))) &
                                 -dot_product(x%dv,matmul(m%spin,lin%at%p(:,b)))
         end associate
         sbar%omega = sbar%omega+ni%omega+x%omega
         sbar%accel = sbar%accel+x%accel
         sbar%psi = sbar%psi+x%azimuth
         sbar%rate_y = sbar%rate_y+x%rate_y+ni%rate_y
         sbar%acc_y = sbar%acc_y+x%acc_y
         sbar%pitch(b) = sbar%pitch(b)+x%pitch
      end do
   end subroutine

   ! Only the converged load cotangent contributes to the wind table.
   subroutine accumulate_wind(lin,windbar,gradient)
      type(AirLinearization), intent(in) :: lin
      real(wp), intent(in) :: windbar(3,naero,nblade)
      type(WindSection), intent(inout) :: gradient
      integer :: i,b
      do b=1,nblade
         do i=1,naero
            call scatter_wind(gradient,lin%weights(i,b),windbar(:,i,b))
         end do
      end do
   end subroutine
end module
