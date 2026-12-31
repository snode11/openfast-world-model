! SPDX-License-Identifier: Apache-2.0
! Quasi-steady blade element loads. Angles are radians except for the polar abscissae.
! The induction equations, their solution regions and the bounds of the induction factors and of the
! skewed wake correction follow AeroDyn (BEMTUncoupled.f90 and BEMT.f90, inductionFactors0). Where
! AeroDyn finds no root because it lies closer to zero than `edge`, the root is still computed here.
module FAST_Farm_WorldModel_Aero
   use, intrinsic :: iso_fortran_env, only: wp => real64, real32
   use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
   implicit none
   private
   integer, parameter, public :: naero = 19
   integer, parameter :: nb = 3, n = naero
   real(wp), parameter :: pi = acos(-1._wp), degrees = 180/pi
   real(wp), parameter :: edge = 10*real(sqrt(epsilon(1._real32)),wp)
   public :: AeroModel, AeroLinearization, disk_skew, node_loads, aero_loads, aero_jvp, aero_vjp

   type AeroModel
      real(wp) :: hub, tip, rho, radius(n), chord(n), twist(n), offset(3,n)
      integer :: foil(n)
      ! Coefficients in ascending power, Cl/Cd/Cm, interval, airfoil order.
      real(wp), allocatable :: knots(:), coeff(:,:,:,:)
   end type

   type AeroLinearization
      private
      ! Each load depends on local Vx, Vy, theta and the three components of the disk mean.
      real(wp) :: jac(3,6,n,nb)
      logical :: valid = .false.
   end type

   ! Bounded induction factors at an inflow angle. The columns of grad and the entries of dr, the
   ! derivatives of the factors and of the residual, are partials in phi and theta at fixed velocities.
   ! rate is minus the derivative of the residual in Vx.
   type InductionPoint
      real(wp) :: axial, swirl, grad(2,2), dr(2), rate
      logical :: valid = .false.
   end type

   type Disk
      real(wp) :: along, size, radial(3,nb), direction(3), dangle(3)
   end type
contains
   subroutine polar(m, i, angle, value, slope)
      type(AeroModel), intent(in) :: m
      integer, intent(in) :: i
      real(wp), intent(in) :: angle
      real(wp), intent(out) :: value(3)
      real(wp), optional, intent(out) :: slope(3)
      real(wp) :: x
      integer :: lo, hi, mid
      x = degrees*angle-360*anint(angle/(2*pi))
      lo = 1
      hi = size(m%knots)
      do while (hi-lo > 1)
         mid = (hi+lo)/2
         if (x < m%knots(mid)) then
            hi = mid
         else
            lo = mid
         end if
      end do
      x = x-m%knots(lo)
      associate (c => m%coeff(:,:,lo,m%foil(i)))
         value = c(1,:)+x*(c(2,:)+x*(c(3,:)+x*c(4,:)))
         if (present(slope)) slope = degrees*(c(2,:)+x*(2*c(3,:)+3*x*c(4,:)))
      end associate
   end subroutine

   ! The wind enters the disk (momentum state) if phi and Vx have the same sign, otherwise the
   ! propeller brake state holds. With the sign of the state in k, both share a = k/(1+k).
   subroutine induction(m, i, vx, vy, theta, phi, residual, point)
      type(AeroModel), intent(in) :: m
      integer, intent(in) :: i
      real(wp), intent(in) :: vx, vy, theta, phi
      real(wp), intent(out) :: residual
      type(InductionPoint), optional, intent(out) :: point
      real(wp) :: r, s, c, cl(3), slope(3), factor(2), expo(2), loss_angle(2), loss, solidity, ratio, k, kp, g, denom
      real(wp) :: dl(2), df(2), dk(2), dkp(2), ddenom(2), dg(2), dcl(2)
      logical :: brake
      r = m%radius(i)
      s = sin(phi)
      c = cos(phi)
      brake = sign(1._wp,phi)*sign(1._wp,vx) < 0
      if (present(point)) then
         call polar(m, i, phi-theta, cl, slope)
      else
         call polar(m, i, phi-theta, cl)
      end if
      factor = 1.5_wp*[(m%tip-r)/r, (r-m%hub)/m%hub]/abs(s)
      expo = exp(-factor)
      loss_angle = acos(expo)
      loss = max(4/pi**2*product(loss_angle),1.e-4_wp)
      solidity = 3*m%chord(i)/(2*pi*r)
      ratio = vx/vy
      k = merge(-solidity,solidity,brake)*cl(1)*c/(4*loss*s**2)
      kp = sign(solidity,vx)*cl(1)/(4*loss*c)
      ! denom = 1/(1-a). The second form is Buhl's empirical relation.
      g = 0
      if (brake .or. k <= 2._wp/3) then
         denom = 1+k
      else
         g = max(2*loss*k-loss*(4._wp/3-loss),1.e-12_wp)
         denom = 5._wp/3-loss+sqrt(g)
      end if
      residual = s*denom-ratio*c*(1-kp)
      if (.not. present(point)) return
      ! A root is a solution if the flow behind the disk agrees with the state.
      if ((denom > 0) .eqv. brake .or. abs(1-kp) < tiny(kp)) return
      df = 0
      if (loss > 1.e-4_wp) then
         dl = -expo*factor*c/s/sqrt(1-expo**2)
         df(1) = 4/pi**2*dot_product(dl,loss_angle(2:1:-1))
      end if
      dcl = [slope(1),-slope(1)]
      dk = merge(-solidity,solidity,brake)*c/(4*loss*s**2)*dcl-k*df/loss
      dk(1) = dk(1)-k*(s/c+2*c/s)
      dkp = sign(solidity,vx)/(4*loss*c)*dcl-kp*df/loss
      dkp(1) = dkp(1)+kp*s/c
      if (brake .or. k <= 2._wp/3) then
         ddenom = dk
      else
         dg = 0
         if (g > 1.e-12_wp) dg = 2*loss*dk+(2*k-4._wp/3+2*loss)*df
         ddenom = dg/(2*sqrt(g))-df
      end if
      point%rate = c*(1-kp)/vy
      point%dr = s*ddenom+ratio*c*dkp
      point%dr(1) = point%dr(1)+c*denom+ratio*s*(1-kp)
      ! AeroDyn bounds a to [-1, 1.5] and a' to [-1, 1]. Here 1-a = 1/denom changes sign with the state.
      point%grad = 0
      if (brake .and. denom > -2) then
         point%axial = 1.5_wp
      else if (.not. brake .and. denom < 0.5_wp) then
         point%axial = -1
      else
         point%axial = 1-1/denom
         point%grad(1,:) = ddenom/denom**2
      end if
      point%swirl = kp/(1-kp)
      if (abs(point%swirl) > 1) then
         point%swirl = sign(1._wp,point%swirl)
      else
         point%grad(2,:) = dkp/(1-kp)**2
      end if
      point%valid = .true.
   end subroutine

   ! The first two regions of AeroDyn in its order, then the angles closer to zero. The first region
   ! with a valid root holds the solution. `upper` marks the regions in which phi has the sign of Vx.
   ! Without `allowed` the others are tried first.
   subroutine solve(m, i, vx, vy, theta, allowed, upper, axial, swirl, deriv, error)
      type(AeroModel), intent(in) :: m
      integer, intent(in) :: i
      real(wp), intent(in) :: vx, vy, theta
      logical, intent(in) :: allowed
      logical, intent(out) :: upper
      real(wp), intent(out) :: axial, swirl, deriv(2,3)
      character(*), intent(out) :: error
      real(wp), parameter :: ends(2,4) = reshape([edge,pi/2-edge, -pi/4,-edge, 1.e-9_wp,edge, -edge,-1.e-9_wp],[2,4])
      integer :: order(4), j
      real(wp) :: phi, dphi(3), lift(3), slope(3)
      type(InductionPoint) :: point
      logical :: stalled
      upper = allowed
      stalled = .false.
      error = 'tangential inflow must be positive'
      if (vy < tiny(vy)) return
      order = [1,2,3,4]
      if (.not. allowed) order = [2,1,4,3]
      error = 'no inflow solution'
      do j = 1,4
         call find(sign(1._wp,vx)*ends(1,order(j)), sign(1._wp,vx)*ends(2,order(j)))
         if (stalled) return
         if (point%valid) exit
      end do
      if (.not. point%valid) then
         ! Without lift the residual vanishes at the undisturbed angle, also at zero axial inflow.
         call polar(m, i, atan2(vx,vy)-theta, lift, slope)
         if (abs(lift(1)) > 0 .or. abs(slope(1)) > 0) return
         upper = .true.
         axial = 0
         swirl = 0
         deriv = 0
         error = ''
         return
      end if
      upper = mod(order(j),2) == 1
      axial = point%axial
      swirl = point%swirl
      error = 'singular inflow derivative'
      if (.not. all(ieee_is_finite(point%dr)) .or. abs(point%dr(1)) < tiny(phi)) return
      ! The residual depends on the velocities through -(Vx/Vy)*cos(phi)*(1-kp) and 1-kp = 1/(1+a').
      dphi = [point%rate,-point%rate*vx/vy,-point%dr(2)]/point%dr(1)
      deriv(1,:) = point%grad(1,1)*dphi
      deriv(2,:) = point%grad(2,1)*dphi
      deriv(:,3) = deriv(:,3)+point%grad(:,2)
      error = ''
   contains
      ! Ridders' iteration. Only the residual at the root enters the tangent.
      subroutine find(from, to)
         real(wp), intent(in) :: from, to
         real(wp) :: lo, hi, first, last, mid, half, root, value
         integer :: trial
         point%valid = .false.
         lo = from
         hi = to
         call induction(m, i, vx, vy, theta, lo, first)
         call induction(m, i, vx, vy, theta, hi, last)
         if (.not. all(ieee_is_finite([first,last])) .or. first*last > 0) return
         do trial = 1,60
            mid = (lo+hi)/2
            call induction(m, i, vx, vy, theta, mid, half)
            root = sqrt(half**2-first*last)
            phi = mid
            if (root > 0) phi = mid+(mid-lo)*sign(1._wp,first-last)*half/root
            if (.not. ieee_is_finite(phi)) phi = mid
            call induction(m, i, vx, vy, theta, phi, value)
            if (abs(value) < 1.e-13_wp) exit
            if (half*value < 0) then
               lo = mid
               first = half
               hi = phi
               last = value
            else if (first*value < 0) then
               hi = phi
               last = value
            else
               lo = phi
               first = value
            end if
         end do
         call induction(m, i, vx, vy, theta, phi, value, point)
         stalled = .not. ieee_is_finite(value) .or. abs(value) > 1.e-10_wp
         if (stalled) error = 'inflow angle not converged'
      end subroutine
   end subroutine

   ! Ground axes. Shaft and blade directions are fixed when differentiating the mean.
   subroutine geometry(flow, shaft, blade, chi0, cosine, d, message)
      real(wp), intent(in) :: flow(3,n,nb), shaft(3), blade(3,nb)
      real(wp), intent(out) :: chi0(nb), cosine(nb)
      type(Disk), intent(out) :: d
      character(*), intent(out) :: message
      real(wp) :: axis(3), mean(3), flat(3), length
      integer :: b, i
      character(96) :: detail
      message = 'invalid shaft direction'
      if (.not. all(ieee_is_finite(shaft)) .or. norm2(shaft) < tiny(length)) return
      axis = shaft/norm2(shaft)
      do b = 1,nb
         do i = 1,n
            if (.not. all(ieee_is_finite(flow(:,i,b)))) then
               write(detail,'(a,i0,a,i0)') 'invalid flow at blade ',b,', node ',i
               message = detail
               return
            end if
         end do
         d%radial(:,b) = blade(:,b)-dot_product(blade(:,b),axis)*axis
         length = norm2(d%radial(:,b))
         message = 'invalid projected blade direction'
         if (.not. ieee_is_finite(length) .or. length <= epsilon(length)*norm2(blade(:,b))) return
         d%radial(:,b) = d%radial(:,b)/length
      end do
      mean = sum(sum(flow,dim=2)/n,dim=2)/nb
      d%along = dot_product(mean,axis)
      flat = mean-d%along*axis
      d%size = norm2(flat)
      ! At axial alignment the direction and its derivative are defined as zero.
      ! The whole correction has a nonzero forward-flow derivative. At zero mean or
      ! exact reverse alignment there is no unique limit, so its mean derivative is zero.
      if (d%size <= 8*epsilon(length)*abs(d%along)) then
         d%size = 0
         d%direction = 0
         d%dangle = 0
         chi0 = 0
         if (d%along < 0) chi0 = pi
      else
         d%direction = flat/d%size
         d%dangle = (d%along*d%direction-d%size*axis)/(d%along**2+d%size**2)
         chi0 = atan2(d%size,d%along)
      end if
      cosine = matmul(d%direction,d%radial)
      message = ''
   end subroutine

   subroutine disk_skew(flow, shaft, blade, chi0, cosine, message)
      real(wp), intent(in) :: flow(3,n,nb), shaft(3), blade(3,nb)
      real(wp), intent(out) :: chi0(nb), cosine(nb)
      character(*), intent(out) :: message
      type(Disk) :: d
      call geometry(flow, shaft, blade, chi0, cosine, d, message)
   end subroutine

   ! Local columns are Vx, Vy, theta, mean x, mean y, mean z.
   subroutine section(m, i, b, vx, vy, theta, chi0, cosine, allowed, load, upper, jac, error, d)
      type(AeroModel), intent(in) :: m
      integer, intent(in) :: i, b
      real(wp), intent(in) :: vx, vy, theta, chi0, cosine
      logical, intent(in) :: allowed
      real(wp), intent(out) :: load(3), jac(3,6)
      logical, intent(out) :: upper
      character(*), intent(out) :: error
      type(Disk), optional, intent(in) :: d
      real(wp) :: axial, swirl, deriv(2,3), scale, half, lean, curve, gain, da(6), dx(6), dy(6), dp(6), dphi(6), dalpha(6)
      real(wp) :: x, y, speed2, phi, c, s, pressure, chord, coef(3), slope(3), normal, tangent, dn, dt
      error = ''
      load = 0
      jac = 0
      upper = .true.
      if (.not. all(ieee_is_finite([vx,vy,theta,chi0,cosine]))) then
         error = 'invalid aerodynamic input'
         return
      end if
      ! AeroDyn fixes the induction factors at the root and tip nodes, where the loss factor is zero.
      axial = 1
      swirl = 0
      da = 0
      dy = 0
      if (i > 1 .and. i < n) then
         call solve(m, i, vx, vy, theta, allowed, upper, axial, swirl, deriv, error)
         if (len_trim(error) /= 0) return
         scale = 15*pi/32*m%radius(i)/m%radius(n)
         half = (0.6_wp*axial+1)/2
         lean = 1
         curve = 0
         if (half*chi0 < pi/4) then
            lean = tan(half*chi0)
            curve = 1+lean**2
         end if
         gain = 1+scale*lean*cosine
         da(:3) = (gain+axial*scale*cosine*curve*0.3_wp*chi0)*deriv(1,:)
         if (present(d)) then
            if (d%size > 0) then
               da(4:) = axial*scale*(cosine*half*curve*d%dangle &
                        +lean/d%size*(d%radial(:,b)-cosine*d%direction))
            else if (d%along > 0) then
               ! tan(half*chi0)*cosine tends to half*(radial . flat)/along.
               da(4:) = axial*scale*half*d%radial(:,b)/d%along
            end if
         end if
         axial = axial*gain
         dy(:3) = vy*deriv(2,:)
      end if
      x = vx*(1-axial)
      y = vy*(1+swirl)
      dx = -vx*da
      dx(1) = dx(1)+1-axial
      dy(2) = dy(2)+1+swirl
      speed2 = x**2+y**2
      if (speed2 <= tiny(speed2)) return
      phi = atan2(x,y)
      dphi = (y*dx-x*dy)/speed2
      dalpha = dphi
      dalpha(3) = dalpha(3)-1
      call polar(m, i, phi-theta, coef, slope)
      c = cos(phi)
      s = sin(phi)
      chord = m%chord(i)
      pressure = 0.5_wp*m%rho*speed2*chord
      dp = m%rho*chord*(x*dx+y*dy)
      normal = coef(1)*c+coef(2)*s
      tangent = coef(1)*s-coef(2)*c
      dn = slope(1)*c+slope(2)*s
      dt = slope(1)*s-slope(2)*c
      load = pressure*[normal,tangent,chord*coef(3)]
      jac(1,:) = normal*dp+pressure*(dn*dalpha-tangent*dphi)
      jac(2,:) = tangent*dp+pressure*(dt*dalpha+normal*dphi)
      jac(3,:) = chord*(coef(3)*dp+pressure*slope(3)*dalpha)
      if (.not. all(ieee_is_finite(load)) .or. .not. all(ieee_is_finite(jac))) error = 'nonfinite load or derivative'
   end subroutine

   ! A node with false in allowed takes the lower branch where it exists.
   ! Root and tip are marked true and do not participate in branch selection.
   subroutine evaluate(m, vx, vy, theta, chi0, cosine, load, upper, message, allowed, d, lin)
      type(AeroModel), intent(in) :: m
      real(wp), intent(in) :: vx(n,nb), vy(n,nb), theta(n,nb), chi0(nb), cosine(nb)
      real(wp), intent(out) :: load(3,n,nb)
      logical, intent(out) :: upper(n,nb)
      character(*), intent(out) :: message
      logical, optional, intent(in) :: allowed(n,nb)
      type(Disk), optional, intent(in) :: d
      type(AeroLinearization), optional, intent(out) :: lin
      integer :: b, i
      logical :: permit
      real(wp) :: jac(3,6)
      character(64) :: error
      character(128) :: detail
      message = 'invalid aerodynamic model'
      if (.not. allocated(m%knots) .or. .not. allocated(m%coeff)) return
      if (size(m%knots) < 2 .or. any(shape(m%coeff) /= [4,3,size(m%knots)-1,size(m%coeff,4)])) return
      if (any(m%foil < 1) .or. any(m%foil > size(m%coeff,4))) return
      if (m%hub <= 0 .or. m%rho <= 0 .or. any(m%chord <= 0) .or. m%radius(1) < m%hub .or. &
          m%radius(n) > m%tip .or. any(m%radius(2:) <= m%radius(:n-1))) return
      permit = .true.
      do b = 1,nb
         do i = 1,n
            if (present(allowed)) permit = allowed(i,b)
            call section(m, i, b, vx(i,b), vy(i,b), theta(i,b), chi0(b), cosine(b), permit, &
                         load(:,i,b), upper(i,b), jac, error, d)
            if (len_trim(error) /= 0) then
               write(detail,'(a,i0,a,i0,a,a)') 'blade ',b,', node ',i,': ',trim(error)
               message = detail
               return
            end if
            if (present(lin)) lin%jac(:,:,i,b) = jac
         end do
      end do
      if (present(lin)) lin%valid = .true.
      message = ''
   end subroutine

   ! Output order: normal force, tangential force, pitching moment, all per unit length.
   subroutine node_loads(m, vx, vy, theta, chi0, cosine, load, upper, message, allowed)
      type(AeroModel), intent(in) :: m
      real(wp), intent(in) :: vx(n,nb), vy(n,nb), theta(n,nb), chi0(nb), cosine(nb)
      real(wp), intent(out) :: load(3,n,nb)
      logical, intent(out) :: upper(n,nb)
      character(*), intent(out) :: message
      logical, optional, intent(in) :: allowed(n,nb)
      call evaluate(m, vx, vy, theta, chi0, cosine, load, upper, message, allowed)
   end subroutine

   subroutine aero_loads(m, vx, vy, theta, flow, shaft, blade, load, upper, message, allowed, lin)
      type(AeroModel), intent(in) :: m
      real(wp), intent(in) :: vx(n,nb), vy(n,nb), theta(n,nb), flow(3,n,nb), shaft(3), blade(3,nb)
      real(wp), intent(out) :: load(3,n,nb)
      logical, intent(out) :: upper(n,nb)
      character(*), intent(out) :: message
      logical, optional, intent(in) :: allowed(n,nb)
      type(AeroLinearization), optional, intent(out) :: lin
      type(Disk) :: d
      real(wp) :: chi0(nb), cosine(nb)
      call geometry(flow, shaft, blade, chi0, cosine, d, message)
      if (len_trim(message) /= 0) return
      call evaluate(m, vx, vy, theta, chi0, cosine, load, upper, message, allowed, d, lin)
   end subroutine

   subroutine aero_jvp(lin, dvx, dvy, dtheta, dflow, dload, message)
      type(AeroLinearization), intent(in) :: lin
      real(wp), intent(in) :: dvx(n,nb), dvy(n,nb), dtheta(n,nb), dflow(3,n,nb)
      real(wp), intent(out) :: dload(3,n,nb)
      character(*), intent(out) :: message
      real(wp) :: mean(3)
      integer :: b, i
      message = 'invalid aerodynamic linearization'
      if (.not. lin%valid) return
      message = 'invalid aerodynamic direction'
      if (.not. all(ieee_is_finite(dvx)) .or. .not. all(ieee_is_finite(dvy)) .or. &
          .not. all(ieee_is_finite(dtheta)) .or. .not. all(ieee_is_finite(dflow))) return
      mean = sum(sum(dflow,dim=2),dim=2)/(n*nb)
      do b = 1,nb
         do i = 1,n
            dload(:,i,b) = matmul(lin%jac(:,:,i,b),[dvx(i,b),dvy(i,b),dtheta(i,b),mean])
         end do
      end do
      message = ''
   end subroutine

   subroutine aero_vjp(lin, loadbar, vxbar, vybar, thetabar, flowbar, message)
      type(AeroLinearization), intent(in) :: lin
      real(wp), intent(in) :: loadbar(3,n,nb)
      real(wp), intent(out) :: vxbar(n,nb), vybar(n,nb), thetabar(n,nb), flowbar(3,n,nb)
      character(*), intent(out) :: message
      real(wp) :: meanbar(3), row(6)
      integer :: b, i
      message = 'invalid aerodynamic linearization'
      if (.not. lin%valid) return
      message = 'invalid load cotangent'
      if (.not. all(ieee_is_finite(loadbar))) return
      meanbar = 0
      do b = 1,nb
         do i = 1,n
            row = matmul(loadbar(:,i,b),lin%jac(:,:,i,b))
            vxbar(i,b) = row(1)
            vybar(i,b) = row(2)
            thetabar(i,b) = row(3)
            meanbar = meanbar+row(4:)
         end do
      end do
      do i = 1,3
         flowbar(i,:,:) = meanbar(i)/(n*nb)
      end do
      message = ''
   end subroutine
end module FAST_Farm_WorldModel_Aero
